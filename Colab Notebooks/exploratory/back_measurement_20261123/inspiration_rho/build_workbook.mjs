// Build with the bundled @oai/artifact-tool runtime. The input is exported by make_tables.py.
import fs from "node:fs/promises";
import path from "node:path";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";

const [input, output] = process.argv.slice(2);
if (!input || !output) throw new Error("Usage: node build_workbook.mjs tables.json result.xlsx");
const spec = JSON.parse(await fs.readFile(input, "utf8"));
const workbook = Workbook.create();
const ink = "#173446", accent = "#155666", pale = "#EAF4F3";
const font = "Calibri";
const indexAddress = (sheet, r, c, h, w) => sheet.getRangeByIndexes(r, c, h, w);
const previews = path.join(path.dirname(input), "previews");
await fs.mkdir(previews, { recursive: true });
await fs.mkdir(path.dirname(output), { recursive: true });

for (const tab of spec) {
  const sheet = workbook.worksheets.add(tab.name);
  sheet.showGridLines = false;
  const w = tab.columns.length, h = tab.rows.length;
  if (!h || tab.rows.some(row => row.length !== w)) throw new Error("Неполная таблица " + tab.name);
  for (const [i, [value, fill, textColor, size, height]] of [
    [tab.title, ink, "#FFFFFF", 15, 34],
    [tab.description, pale, ink, 11, 38],
    [tab.source, "#F6F8F9", "#405863", 10, 30],
  ].entries()) {
    const strip = indexAddress(sheet, i, 0, 1, w);
    strip.merge();
    sheet.getCell(i, 0).values = [[value]];
    strip.format = {fill, font: {name: font, size, color: textColor, bold: i === 0},
      horizontalAlignment: "left", verticalAlignment: "center", wrapText: true, rowHeight: height};
  }
  const header = indexAddress(sheet, 3, 0, 1, w);
  header.values = [tab.columns.map(c => c.title)];
  header.format = {fill: accent, font: {name: font, size: 11, color: "#FFFFFF", bold: true},
    wrapText: true, horizontalAlignment: "left", verticalAlignment: "center", rowHeight: 43};
  const body = indexAddress(sheet, 4, 0, h, w);
  body.values = tab.rows;
  body.format.font = {name: font, size: 11, color: ink};
  body.format.rowHeight = tab.rowHeight || 22;
  body.format.verticalAlignment = "center";
  if (tab.wrap) body.format.wrapText = true;
  for (let i = 0; i < h; i++) {
    if (i % 2 === 1) indexAddress(sheet, 4 + i, 0, 1, w).format.fill = "#F2F7F7";
  }
  for (const [i, col] of tab.columns.entries()) {
    const data = indexAddress(sheet, 4, i, h, 1);
    indexAddress(sheet, 3, i, 1, 1).format.columnWidth = col.width;
    if (col.format) data.setNumberFormat(col.format);
    if (col.input) data.format.font.color = "#145678";
  }
  for (const [row, col, formula] of tab.formulas || []) {
    sheet.getCell(4 + row, col).formulas = [[formula]];
  }
  sheet.freezePanes.freezeRows(4);
}

workbook.recalculate();
const audits = [];
for (const [i, tab] of spec.entries()) {
  const range = "A1:" + (tab.previewCol || String.fromCharCode(64 + tab.columns.length)) + Math.min(13, tab.rows.length + 4);
  const preview = await workbook.render({sheetName: tab.name, range, scale: 0.86, format: "png"});
  await fs.writeFile(path.join(previews, String(i + 1) + ".png"), new Uint8Array(await preview.arrayBuffer()));
  const inspected = await workbook.inspect({kind: "table", sheetId: tab.name, range: "A4:D8", maxChars: 900, tableMaxRows: 5, tableMaxCols: 4});
  audits.push({sheet: tab.name, rows: tab.rows.length, preview: range, inspection: inspected.ndjson || inspected.summary || String(inspected)});
}
await fs.writeFile(path.join(previews, "inspect.json"), JSON.stringify(audits, null, 2));
const result = await SpreadsheetFile.exportXlsx(workbook);
await result.save(output);
console.log(spec.map(tab => tab.name + " (" + tab.rows.length + ")").join(", "));

